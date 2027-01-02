// Existing regression cases; shared fixtures and browser setup live in harness.mjs.
import { ADMIN_STATUS } from "./harness.mjs";

export async function testRuntimeCompatibilityGuidance({ page, origin }) {
  const calls = [];
  let outcome = "incompatible";
  let identity = "old-runtime";
  await page.route("**/admin/status", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...ADMIN_STATUS, runtime_compatibility_identity: identity }) }));
  await page.route("**/admin/library/search**", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ results: [{ repo: "test/Model-GGUF" }] }) }));
  await page.route("**/admin/library/repo**", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ options: [{ file: "model-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 1024, fit: "fits" }] }) }));
  await page.route("**/admin/library/compatibility", route => {
    calls.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ status: outcome, label: outcome === "incompatible" ? "Requires a different runtime" : "Architecture recognized", detail: "Runtime architecture assessment.", action: "Review runtime requirements.", scope: "Encoding and inference remain unverified.", runtime: "llama-server", runtime_fingerprint: identity, architecture: "llama" }) });
  });
  await page.goto(origin);
  if (calls.length) throw new Error("compatibility check ran automatically");
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.fill("#library-query", "model");
  await page.click("#library-search button[type=submit]");
  await page.getByRole("button", { name: "Compare versions" }).click();
  const option = page.locator(".library-option");
  await option.getByRole("button", { name: "Check runtime compatibility" }).click();
  await page.waitForFunction(() => document.querySelector(".library-option .library-compatibility")?.textContent.includes("Requires a different runtime"));
  if (calls[0].repo !== "test/Model-GGUF" || calls[0].file !== "model-Q4_K_M.gguf") throw new Error("checked the wrong model file");
  if (!(await option.innerText()).includes("Should fit in graphics memory")) throw new Error("compatibility replaced the memory-fit estimate");
  if (await option.getByRole("button", { name: "Download", exact: true }).isDisabled()) throw new Error("compatibility prevented a deliberate download");
  await option.getByText("What was checked", { exact: true }).click();
  if (!(await option.innerText()).includes("inference remain unverified")) throw new Error("evidence limits were hidden");
  outcome = "recognized";
  await page.locator('.paper-rail a[aria-label="Models"]').click();
  await page.locator("#readiness-card").getByRole("button", { name: "Check runtime compatibility" }).click();
  await page.waitForFunction(() => document.querySelector("#readiness-card .library-compatibility")?.textContent.includes("Architecture recognized"));
  if (calls[1].name !== ADMIN_STATUS.models[0].name) throw new Error("local check used the wrong registration");
  await page.evaluate(() => fetchStatus(true));
  if (!(await page.locator("#readiness-card .library-compatibility").innerText()).includes("Architecture recognized")) throw new Error("unchanged polling lost assessment");
  identity = "new-runtime";
  await page.evaluate(() => fetchStatus(true));
  if (!(await page.locator("#readiness-card .library-compatibility").innerText()).includes("has not been checked")) throw new Error("runtime change retained stale assessment");
  if (!(await option.locator(".library-compatibility").innerText()).includes("Runtime changed")) throw new Error("remote result retained a stale runtime assessment");
}

export async function testLibraryPublisherAvatars({ page, origin }) {
  const avatarRequests = [];
  await page.route("https://huggingface.co/api/avatars/**", route => {
    avatarRequests.push(route.request().url());
    if (route.request().url().endsWith("/missing")) return route.abort();
    return route.fulfill({ status: 200, contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36"><rect width="36" height="36" fill="green"/></svg>' });
  });
  await page.route("**/admin/library/search**", route => route.fulfill({
    status: 200, contentType: "application/json",
    body: JSON.stringify({ results: [
      { repo: "unsloth/model-GGUF" }, { repo: "missing/model-GGUF" }, { repo: "<script>/model-GGUF" },
    ] }),
  }));
  await page.goto(origin);
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.fill("#library-query", "model");
  await page.click("#library-search button[type=submit]");
  await page.waitForFunction(() => document.querySelector(".library-publisher-avatar img")?.naturalWidth > 0);
  await page.waitForFunction(() => document.querySelectorAll(".library-repo")[1]?.querySelector(".library-publisher-avatar img") === null);
  const cards = page.locator(".library-repo");
  if (!(await cards.first().innerText()).includes("Published by unsloth on Hugging Face")) throw new Error("publisher attribution missing");
  if ((await cards.nth(1).locator(".library-publisher-avatar").innerText()) !== "MI") throw new Error("failed image did not retain initials");
  if (await cards.nth(2).locator("img, script").count()) throw new Error("invalid publisher generated active markup or image URL");
  const img = cards.first().locator("img");
  if ((await img.getAttribute("referrerpolicy")) !== "no-referrer") throw new Error("avatar leaked page referrer");
  if (avatarRequests.length !== 2) throw new Error(`unexpected avatar requests: ${avatarRequests}`);
  await page.setViewportSize({ width: 390, height: 844 });
  if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) throw new Error("publisher identity overflowed mobile layout");
}

export async function testLibrarySearchAndDownload({ page, origin }) {
  const downloads = [];
  let postDownloadStatusReads = 0;
  let showDownloadedModels = false;
  let includeUnregisteredJob = false;
  await page.route("**/admin/status", route => {
    if (downloads.length && ++postDownloadStatusReads > 1) showDownloadedModels = true;
    const downloaded = showDownloadedModels ? [
      { ...ADMIN_STATUS.models[1], name: "qwen3-q4_k_m", display_name: "Qwen 3 Q4" },
      { ...ADMIN_STATUS.models[1], name: "gemma-q8", display_name: "Gemma Q8" },
    ] : [];
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...ADMIN_STATUS, models: [...ADMIN_STATUS.models, ...downloaded] }) });
  });
  await page.route("**/admin/library/search**", route => route.fulfill({
    status: 200, contentType: "application/json",
    body: JSON.stringify({ results: [{ repo: "unsloth/<b>Qwen3</b>-GGUF", downloads: 1200, likes: 40 }] }),
  }));
  await page.route("**/admin/library/repo**", route => route.fulfill({
    status: 200, contentType: "application/json",
    body: JSON.stringify({ repo: "unsloth/<b>Qwen3</b>-GGUF", vision: true, vram_mb: 24576, options: [
      { file: "Qwen3-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 5000, shards: 1, fit: "fits", need_mb: 6584 },
      { file: "Q8/Qwen3-Q8_0-00001-of-00002.gguf", quant: "Q8_0", size_mb: 30000, shards: 2, fit: "too_big", need_mb: 31584 },
    ] }),
  }));
  await page.route("**/admin/library/download", route => {
    downloads.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ id: "j1", status: "queued" }) });
  });
  await page.route("**/admin/library/jobs", route => {
    const jobs = downloads.length ? [{ id: "j1", repo: "unsloth/Qwen3-GGUF", file: "Qwen3-Q4_K_M.gguf", status: "done", registered: ["qwen3-q4_k_m", "gemma-q8"], bytes_done: 1, bytes_total: 1, started_at: 1 }] : [];
    if (includeUnregisteredJob) jobs.push({ id: "j2", repo: "unsloth/Other-GGUF", file: "other-Q4.gguf", status: "done", registered: [], bytes_done: 1, bytes_total: 1, started_at: 2 });
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ jobs }) });
  });
  await page.goto(origin);
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.fill("#library-query", "qwen3");
  await page.click("#library-search button[type=submit]");
  await page.waitForSelector(".library-repo h3");
  if (await page.locator(".library-repo b").count() !== 0) throw new Error("repo name was rendered as HTML");
  await page.locator(".library-repo button", { hasText: "Compare versions" }).click();
  await page.waitForSelector(".library-option .status-pill");
  const badges = await page.locator(".library-option .status-pill").allInnerTexts();
  if (badges[0] !== "Needs about 6 GB of 24 GB" || badges[1] !== "Needs about 31 GB · more than this card's 24 GB") throw new Error(`unexpected badges ${badges}`);
  const firstRow = await page.locator(".library-option").first().innerText();
  if (!firstRow.includes("4-bit compressed") || !firstRow.includes("4.9 GiB") || !firstRow.includes("less memory")) throw new Error(`unexpected row ${firstRow}`);
  if (await page.locator(".library-technical").first().evaluate(node => node.open)) throw new Error("technical detail was expanded by default");
  await page.locator(".library-technical summary").first().click();
  if (!(await page.locator(".library-technical").first().innerText()).includes("Q4_K_M")) throw new Error("exact encoding missing from expandable details");
  if (!(await page.locator(".library-options").innerText()).includes("size is included in the download totals")) throw new Error("projector download cost was not explained");
  await page.locator(".library-option button", { hasText: "Download" }).first().click();
  await page.waitForFunction(() => document.querySelector("#library-jobs")?.textContent.includes("downloaded and added"));
  if (downloads.length !== 1 || downloads[0].file !== "Qwen3-Q4_K_M.gguf" || downloads[0].size_mb !== 5000) throw new Error("download request was wrong");
  if (!(await page.locator("#library-jobs").innerText()).includes("Registration is not visible yet")) throw new Error("pending registration was not explained");
  if ((await page.locator(".model-card.selected h3").innerText()) !== "Qwen 3") throw new Error("job completion changed the current model selection");
  await page.locator("#library-jobs").getByRole("button", { name: "Refresh to review" }).click();
  await page.getByRole("button", { name: "Review model qwen3-q4_k_m" }).waitFor();
  await page.getByRole("button", { name: "Review model gemma-q8" }).waitFor();

  await page.locator('.paper-rail a[aria-label="Models"]').click();
  const qwenCard = page.locator(".model-card", { has: page.locator("h3", { hasText: "Qwen 3 Q4" }) });
  const details = qwenCard.locator("details");
  await details.locator("summary").click();
  if (!(await details.evaluate(node => node.open))) throw new Error("Advanced details did not open before review");
  await page.getByRole("button", { name: "Review model qwen3-q4_k_m" }).focus();
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelector(".model-card.selected h3")?.textContent === "Qwen 3 Q4" && document.activeElement?.id === "readiness-title");
  if (!page.url().endsWith("/")) throw new Error("review did not expose Models view");
  if ((await page.locator("#chat-primary").getAttribute("href")) !== "/chat?model=qwen3-q4_k_m") throw new Error("review did not set the exact chat model");
  if (!(await page.locator(".model-card.selected details").evaluate(node => node.open))) throw new Error("Advanced details state was lost during review");

  await page.getByRole("button", { name: "Review model gemma-q8" }).click();
  await page.waitForFunction(() => document.querySelector(".model-card.selected h3")?.textContent === "Gemma Q8");
  if ((await page.locator("#chat-primary").getAttribute("href")) !== "/chat?model=gemma-q8") throw new Error("second review action did not select its exact model");
  includeUnregisteredJob = true;
  await page.evaluate(() => pollLibraryJobs({ refreshStatus: false }));
  await page.locator("#library-jobs").getByRole("button", { name: "View your models" }).waitFor();
  await page.locator("#library-jobs").getByRole("button", { name: "View your models" }).click();
  await page.waitForFunction(() => document.activeElement?.id === "choose-title");
  if ((await page.locator("#chat-primary").getAttribute("href")) !== "/chat?model=gemma-q8") throw new Error("generic route guessed a model or changed selection");
}


export async function testModelChoiceExplanations({ page, origin }) {
  await page.route("**/admin/library/search**", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ results: [{ repo: "test/Choices-GGUF" }] }) }));
  await page.route("**/admin/library/repo**", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ vram_mb: null, vision: false, options: [
    { file: "unknown-<img>.gguf", quant: "unknown", size_mb: 0, shards: 1, fit: "unknown" },
    { file: "small-IQ3_S.gguf", quant: "IQ3_S", size_mb: 2000, shards: 1, fit: "tight" },
    { file: "medium-Q6_K.gguf", quant: "Q6_K", size_mb: 4000, shards: 1, fit: "fits" },
    { file: "large-BF16.gguf", quant: "BF16", size_mb: 10000, shards: 1, fit: "too_big" },
  ] }) }));
  await page.goto(origin);
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.fill("#library-query", "choices");
  await page.locator("#library-search button").click();
  await page.getByRole("button", { name: "Compare versions" }).click();
  await page.waitForSelector(".library-technical");
  const choices = await page.locator(".library-options").innerText();
  for (const phrase of ["Compression not reported", "Size not reported", "Graphics memory unknown", "GPU memory capacity is unavailable", "3-bit compressed", "Short chats only", "short conversation", "6-bit compressed", "middle ground", "16-bit precision", "larger download"]) {
    if (!choices.includes(phrase)) throw new Error(`missing plain-language explanation: ${phrase}`);
  }
  if (await page.locator(".library-options img").count()) throw new Error("remote filename was rendered as HTML");
  if (await page.locator(".library-technical").evaluateAll(nodes => nodes.some(node => node.open))) throw new Error("technical details were expanded automatically");
  await page.locator(".library-technical summary").first().click();
  if (!(await page.locator(".library-technical").first().innerText()).includes("unknown-<img>.gguf")) throw new Error("exact unknown filename not preserved safely");
  if ((await page.locator(".library-option > button").count()) !== 4) throw new Error("model options lack clear download actions");
  await page.setViewportSize({ width: 390, height: 844 });
  if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) throw new Error("mobile model choices overflow horizontally");
}

export async function testDownloadRecovery({ page, origin }) {
  let jobs = [{ id: "failed", repo: "test/Recover", file: "nested/model-Q4.gguf", status: "error", error: "Connection interrupted <script>bad()</script>", bytes_total: 5000 * 1048576, started_at: 1 }];
  let rejectRetry = true;
  let releaseRejected;
  let signalRejected;
  const rejectedStarted = new Promise(resolve => { signalRejected = resolve; });
  let releaseRetry;
  let signalRetry;
  const startedRetry = new Promise(resolve => { signalRetry = resolve; });
  const submissions = [];
  await page.route("**/admin/library/jobs", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ jobs }) }));
  await page.route("**/admin/library/download", async route => {
    submissions.push(route.request().postDataJSON());
    if (rejectRetry) {
      signalRejected();
      await new Promise(resolve => { releaseRejected = resolve; });
      return route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Try again later" }) });
    }
    signalRetry();
    await new Promise(resolve => { releaseRetry = resolve; });
    jobs = [{ ...jobs[0], id: "retried", status: "queued", error: null, started_at: 2 }, ...jobs];
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(jobs[0]) });
  });
  await page.goto(origin);
  await page.waitForSelector("#library-jobs .library-technical");
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.fill("#library-query", "keep my search");
  await page.locator('.paper-rail a[aria-label="Models"]').click();
  await page.locator(".model-card").nth(1).click();
  const originalSelection = await page.evaluate(() => selectedModel);
  if (!(await page.locator("#library-jobs .library-technical").isVisible()) || await page.locator("#library-jobs script").count()) throw new Error("unsafe download diagnostic rendering");
  if (await page.locator("#library-jobs details").evaluate(node => node.open)) throw new Error("download diagnostics expanded automatically");
  await page.locator("#library-jobs details summary").click();
  if (!(await page.locator("#library-jobs pre").innerText()).includes("<script>bad()</script>")) throw new Error("exact error not preserved safely");
  const retry = page.locator("#library-jobs button").filter({ hasText: "Retry download" });
  await retry.click();
  await rejectedStarted;
  await page.evaluate(() => pollLibraryJobs({ refreshStatus: false }));
  if (!(await retry.isDisabled())) throw new Error("polling replaced a busy retry with an enabled button");
  releaseRejected();
  await page.waitForFunction(() => document.querySelector("#library-recovery-status")?.textContent.includes("Could not start"));
  await page.waitForFunction(() => !document.querySelector('#library-jobs button[aria-label^="Retry download"]')?.disabled);
  if (await retry.isDisabled()) throw new Error("failed retry did not re-enable its replaced button");
  rejectRetry = false;
  const retryPending = page.evaluate(() => Promise.all([libraryController.retry(libraryJobs[0]), libraryController.retry(libraryJobs[0])]));
  await startedRetry;
  if (submissions.length !== 2) throw new Error("duplicate retries submitted overlapping downloads");
  releaseRetry();
  await retryPending;
  if (JSON.stringify(submissions[1]) !== JSON.stringify({ repo: "test/Recover", file: "nested/model-Q4.gguf", size_mb: 5000 })) throw new Error("retry changed the requested file or size");
  if ((await page.locator("#library-query").inputValue()) !== "keep my search" || (await page.evaluate(() => selectedModel)) !== originalSelection) throw new Error("retry lost the search or model selection");
  if ((await page.locator("#library-jobs button").filter({ hasText: "Retry download" }).count()) !== 0) throw new Error("superseded failure still offers another retry");
  jobs[0] = { ...jobs[0], status: "done", registered: ["gemma"] };
  await page.evaluate(() => pollLibraryJobs());
  if (!(await page.locator("#library-recovery-status").innerText()).includes("Download finished")) throw new Error("queued retry notice did not reflect completion");
  await page.locator("#library-jobs").getByRole("button", { name: "Review model gemma" }).click();
  if ((await page.locator("#chat-primary").getAttribute("href")) !== "/chat?model=gemma") throw new Error("successful retry did not lead to the exact model review");
}

export async function testMissingFileRecovery({ page, origin }) {
  let scans = 0;
  const model = { ...ADMIN_STATUS.models[1], ctx: 8192, file_readiness: { available: false, detail: "Missing file: /models/gemma.gguf" } };
  await page.route("**/admin/status", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...ADMIN_STATUS, models: [model] }) }));
  await page.route("**/admin/scan", route => {
    scans++;
    model.file_readiness = { available: true, detail: "File restored" };
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ found: 1, added: [] }) });
  });
  await page.goto(origin);
  await page.waitForSelector("#readiness-card .toolbar");
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.fill("#library-query", "my replacement query");
  await page.locator('.paper-rail a[aria-label="Models"]').click();
  await page.getByRole("button", { name: "Find replacement", exact: true }).click();
  if (!(await page.locator("#library-title").isVisible()) || (await page.locator("#library-query").inputValue()) !== "my replacement query") throw new Error("replacement action did not preserve search");
  await page.locator('.paper-rail a[aria-label="Models"]').click();
  await page.getByRole("button", { name: "Scan again", exact: true }).click();
  await page.waitForFunction(() => document.querySelector("#chat-primary")?.getAttribute("href") === "/chat?model=gemma");
  if (scans !== 1 || (await page.evaluate(() => selectedModel)) !== "gemma") throw new Error("file recovery changed selection or repeated scanning");
  if (!(await page.locator("#readiness-card").innerText()).includes("8,192")) throw new Error("file recovery discarded existing model settings");
  if ((await page.locator("#library-query").inputValue()) !== "my replacement query") throw new Error("scanning discarded the search");
}



export async function testCompatibilityAbandonedChecks({ page, origin }) {
  let identity = "old-runtime";
  await page.route("**/admin/status", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...ADMIN_STATUS, runtime_compatibility_identity: identity }) }));
  await page.route("**/admin/library/search**", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ results: [{ repo: "test/Model-GGUF" }] }) }));
  await page.route("**/admin/library/repo**", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ options: [{ file: "model-Q4.gguf", quant: "Q4", size_mb: 1024, fit: "fits" }] }) }));
  await page.goto(origin);
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.fill("#library-query", "model");
  await page.click("#library-search button[type=submit]");
  await page.getByRole("button", { name: "Compare versions" }).click();
  await page.evaluate(() => {
    const fetch = window.fetch.bind(window);
    const setTimeout = window.setTimeout.bind(window);
    window.compatAttempts = [];
    window.compatAborts = 0;
    window.fetch = (url, options) => {
      if (url !== "/admin/library/compatibility") return fetch(url, options);
      return new Promise((resolve, reject) => {
        const number = window.compatAttempts.length;
        window.compatAttempts.push(resolve);
        options.signal.addEventListener("abort", () => {
          window.compatAborts++;
          if (number === 0) reject(new DOMException("Aborted", "AbortError"));
        });
        if (number >= 2) resolve(new Response(JSON.stringify({ status: "recognized", label: "Architecture recognized", detail: "Current result.", action: "Review requirements." })));
      });
    };
    // Only the first compatibility deadline is accelerated. Other app timers
    // retain their normal cadence; the subsequent stale request ignores abort.
    window.setTimeout = (fn, ms, ...args) => setTimeout(fn, ms === 30000 && !window.compatAttempts.length ? 20 : ms, ...args);
  });
  const host = page.locator(".library-option .library-compatibility");
  const check = host.getByRole("button", { name: "Check runtime compatibility" });
  await check.click();
  await page.waitForFunction(() => document.querySelector(".library-option .library-compatibility").textContent.includes("timed out"));
  if (await check.isDisabled()) throw new Error("deadline left the check disabled");
  await check.click();
  identity = "new-runtime";
  await page.evaluate(() => fetchStatus(true));
  if (!(await host.innerText()).includes("Runtime changed") || await check.isDisabled()) throw new Error("runtime change did not cancel/reset pending check");
  await check.click();
  await page.waitForFunction(() => document.querySelector(".library-option .library-compatibility").textContent.includes("Current result"));
  await page.evaluate(() => window.compatAttempts[1](new Response(JSON.stringify({ status: "incompatible", label: "Old result", detail: "Stale result." }))));
  if (!(await host.innerText()).includes("Current result") || (await host.innerText()).includes("Stale result")) throw new Error("abandoned response overwrote the current result");
  if (await page.evaluate(() => window.compatAborts) !== 2) throw new Error("timeout/runtime change did not abort fetches");
}

export async function testDiscoverShelves({ page, origin }) {
  const avatarRequests = [];
  await page.route("https://huggingface.co/api/avatars/**", route => {
    avatarRequests.push(route.request().url());
    if (route.request().url().endsWith("/LiquidAI")) return route.abort();
    return route.fulfill({ status: 200, contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><rect width="40" height="40" fill="purple"/></svg>' });
  });
  const entry = (id, author, author_name, extra = {}) => ({
    id, repo: `${author}/${id}-GGUF`, name: `Model <b>${id}</b>`, author, author_name, params: "12B", description: "Plain description.",
    converter: null, downloads: 1234567, license: "apache-2.0", vision: false,
    pick: { file: `${id}-Q4_K_M.gguf`, quant: "Q4_K_M", size_mb: 6652, shards: 1, fit: "fits", need_mb: 8236 }, ...extra,
  });
  const featured = {
    vram_mb: 24576, gpu_name: "Arc Pro B60", offline: false,
    publishers: [
      { id: "google", name: "Google", families: "Gemma" },
      { id: "LiquidAI", name: "Liquid AI", families: "LFM" },
      { id: "Qwen", name: "Qwen", families: "Qwen" },
    ],
    shelves: [
      { id: "start", title: "Good first models", subtitle: "Well-known chat models", entries: ["g12", "big", "broken"] },
      { id: "small", title: "Small and fast", subtitle: "Quick downloads", entries: ["lfm", "tight"] },
    ],
    entries: [
      entry("g12", "google", "Google", { converter: "Unsloth" }),
      entry("big", "google", "Google", { pick: { file: "big-Q4.gguf", quant: "Q4_K_M", size_mb: 30000, fit: "too_big", need_mb: 31584 } }),
      { id: "broken", repo: "Qwen/broken", name: "Broken", author: "Qwen", author_name: "Qwen", params: "8B", description: "", error: "hub down" },
      entry("lfm", "LiquidAI", "Liquid AI", { license: "other" }),
      entry("tight", "google", "Google", { pick: { file: "tight-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 20000, fit: "tight", need_mb: 21300 } }),
    ],
  };
  let featuredCalls = 0;
  await page.route("**/admin/library/featured", route => { featuredCalls++; return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(featured) }); });
  const downloads = [];
  let jobs = [];
  await page.route("**/admin/library/download", route => {
    const body = route.request().postDataJSON();
    downloads.push(body);
    jobs = [{ id: "j1", repo: body.repo, file: body.file, status: "downloading", bytes_done: 25, bytes_total: 100 }];
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ id: "j1" }) });
  });
  await page.route("**/admin/library/jobs", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ jobs }) }));
  await page.route("**/admin/library/search**", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ results: [] }) }));
  await page.route("**/admin/library/repo**", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ vram_mb: 24576, options: [] }) }));

  await page.goto(origin);
  if (featuredCalls) throw new Error("recommendations were fetched before Discover was opened");
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.waitForSelector(".discover-card");
  if (!(await page.locator(".discover-hardware").innerText()).includes("Arc Pro B60 · 24 GB")) throw new Error("hardware line missing");
  const names = await page.locator(".discover-name").allInnerTexts();
  if (names.join("|") !== "Model <b>g12</b>|Model <b>lfm</b>|Model <b>tight</b>") throw new Error(`unexpected cards ${names}`);
  if (await page.locator(".discover-card b b, .discover-card script").count()) throw new Error("card text rendered as HTML");
  const first = await page.locator(".discover-card").first().innerText();
  for (const phrase of ["Google", "file by Unsloth", "Needs about 8 GB of 24 GB", "15 GB to spare", "Apache 2.0", "1.2M downloads", "Get · 6.5 GB"]) {
    if (!first.includes(phrase)) throw new Error(`card missing ${phrase}: ${first}`);
  }
  for (const vague of ["Likely", "Fits your card", "estimate"]) if ((await page.locator("#discover-featured").innerText()).includes(vague)) throw new Error(`vague wording left: ${vague}`);
  if (!(await page.locator(".discover-card").nth(2).innerText()).includes("Room for short chats only")) throw new Error("tight fit not explained");
  if (!(await page.locator(".discover-card").nth(1).innerText()).includes("Custom license")) throw new Error("license not translated");
  await page.waitForFunction(() => document.querySelectorAll(".discover-card")[1]?.querySelector("img.discover-sleeve") === null);
  if ((await page.locator(".discover-card").nth(1).locator(".discover-sleeve-initial").innerText()) !== "L") throw new Error("failed avatar lost its initial");
  if ((await page.locator(".discover-card img").first().getAttribute("referrerpolicy")) !== "no-referrer") throw new Error("avatar leaked referrer");
  if (avatarRequests.some(url => !/^https:\/\/huggingface\.co\/api\/avatars\/(google|LiquidAI)$/.test(url))) throw new Error(`unexpected avatar URL ${avatarRequests}`);
  if ((await page.locator(".discover-publisher").count()) !== 2) throw new Error("publisher with no usable models was listed");

  await page.locator(".discover-publisher", { hasText: "Liquid AI" }).click();
  if ((await page.locator(".discover-name").allInnerTexts()).join() !== "Model <b>lfm</b>") throw new Error("publisher filter failed");
  if ((await page.locator('.discover-publisher[aria-pressed="true"]').count()) !== 1) throw new Error("filter state not exposed");
  await page.locator(".discover-publisher", { hasText: "Liquid AI" }).click();
  if ((await page.locator(".discover-card").count()) !== 3) throw new Error("clearing the filter did not restore shelves");

  await page.getByRole("button", { name: "Download Model <b>g12</b>, 6.5 GB" }).click();
  await page.waitForFunction(() => document.querySelector(".discover-card .discover-foot button.primary")?.textContent === "Downloading 25%");
  if (downloads[0].repo !== "google/g12-GGUF" || downloads[0].file !== "g12-Q4_K_M.gguf" || downloads[0].size_mb !== 6652) throw new Error(`wrong download ${JSON.stringify(downloads)}`);

  await page.getByRole("button", { name: "Other versions of Model <b>lfm</b>" }).click();
  await page.waitForFunction(() => document.querySelector("#library-results .library-repo h3")?.textContent === "LiquidAI/lfm-GGUF");

  await page.setViewportSize({ width: 390, height: 844 });
  if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) throw new Error("Discover shelves overflow on mobile");
}

export async function testDiscoverShelvesOffline({ page, origin }) {
  let calls = 0;
  await page.route("**/admin/library/featured", route => {
    calls++;
    return calls === 1
      ? route.fulfill({ status: 502, contentType: "application/json", body: JSON.stringify({ detail: "no network" }) })
      : route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ vram_mb: null, gpu_name: null, offline: true, publishers: [], shelves: [], entries: [] }) });
  });
  await page.goto(`${origin}/#discover`);
  await page.waitForFunction(() => document.querySelector("#discover-featured")?.textContent.includes("Recommendations are unavailable: no network"));
  await page.locator("#discover-featured").getByRole("button", { name: "Try again" }).click();
  await page.waitForFunction(() => document.querySelector("#discover-featured")?.textContent.includes("need a connection to Hugging Face"));
  if (!(await page.locator(".discover-hardware").innerText()).includes("Graphics memory is unknown")) throw new Error("unknown GPU not explained");
  if (await page.locator("#library-query").isDisabled()) throw new Error("search was blocked while offline");
}

export async function testDiscoverWaitsForAdminToken({ page, origin }) {
  let releaseToken;
  const tokenGate = new Promise(resolve => { releaseToken = resolve; });
  await page.route("**/admin/session-token", async route => {
    await tokenGate;
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ admin_token: "tok" }) });
  });
  const auth = [];
  await page.route("**/admin/library/featured", route => {
    auth.push(route.request().headers().authorization || null);
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ vram_mb: 24576, gpu_name: "Arc Pro B60", offline: false, publishers: [], shelves: [], entries: [] }) });
  });
  await page.goto(`${origin}/#discover`);
  await page.waitForTimeout(150);
  if (auth.length) throw new Error("recommendations were requested before the admin token arrived");
  releaseToken();
  await page.waitForFunction(() => document.querySelector(".discover-hardware")?.textContent.includes("Arc Pro B60"));
  if (auth.join() !== "Bearer tok") throw new Error(`unexpected featured auth ${auth}`);
}

export async function testBLineAsksBeforeDownloading({ page, origin }) {
  const reply = body => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  const installs = [];
  let job = { status: "idle" };
  await page.route("**/api/bline/catalog", route => route.fulfill(reply({ available: true, models: [
    { id: "q", display_name: "Qwen4 35B A3B (B-Line)", needs: "A Battlemage card with 24 GB", notes: "Text only.", added: false },
    { id: "g", display_name: "Muse Glimmer 1.5 30B (B-Line)", needs: "A Battlemage card with 24 GB", notes: "Text only.", added: true }] })));
  await page.route("**/admin/bline/plan**", route => route.fulfill(reply({ model: "q", image: "i@sha256:1", version: "v1.5.12",
    maker: "nxtlvltech", download_bytes: 46.1e9, free_bytes: 90e9, problem: "", license: "Apache-2.0", tried: "2026-12-28", folders: { model: "/models/q" } })));
  await page.route("**/admin/bline/job", route => route.fulfill(reply(job)));
  await page.route("**/admin/bline/install", route => {
    installs.push(route.request().postDataJSON());
    job = { status: "running", step: "Getting the model", done: 2e9, total: 45e9 };
    return route.fulfill(reply(job));
  });
  await page.route("**/admin/bline/cancel", route => { job = { status: "cancelled" }; return route.fulfill(reply({ cancelling: true })); });
  await page.goto(origin);
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  const button = page.getByRole("button", { name: "Install Qwen4 35B A3B (B-Line)" });
  if (await page.locator("#bline-models button:visible").count() !== 1) throw new Error("a model that is added can be installed again");
  await button.click();
  await page.waitForSelector("#bline-confirm", { state: "visible" });
  const question = await page.innerText("#bline-question");
  if (!question.includes("46.1 GB") || !question.includes("not by Arc Llama")) throw new Error("the question left out the size or the maker");
  await page.click("#bline-no");
  if (installs.length) throw new Error("Not now started a download");
  await button.click();
  await page.click("#bline-yes");
  await page.waitForSelector("#bline-progress", { state: "visible" });
  if (installs.length !== 1 || installs[0].image !== "i@sha256:1") throw new Error("sent the wrong install");
  await page.reload();
  await page.locator('.paper-rail a[aria-label="Discover"]').click();
  await page.waitForSelector("#bline-progress", { state: "visible" });
  await page.click("#bline-cancel");
  await page.waitForFunction(() => document.querySelector("#bline-status").textContent.startsWith("Cancelled."));
  if (!await button.isVisible()) throw new Error("no way to try again after a cancel");
}

export async function testLibraryDiskDeleteMessages({ page, origin }) {
  const json = (body, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  let deleteMode = "fail";
  const models = [
    { name: "qwen", size_mb: 2048, files: 1, missing: false, managed: true },
    { name: "gemma", size_mb: 100, files: 1, missing: false, managed: false },
  ];
  await page.route("**/admin/status", route => route.fulfill(json({
    server: { host: "127.0.0.1", port: 11437 },
    gpus: [{ pci_slot: "0000:03:00.0", sycl_index: 0, vram_mb: 24576, name: "Arc Pro B60", backend: "vulkan", enabled: true }],
    models: [
      { name: "qwen", display_name: "Qwen 3", loaded: false, state: "stopped", gpu_pci_slot: "0000:03:00.0", ctx: 8192 },
      { name: "gemma", display_name: "Gemma", loaded: false, state: "stopped", gpu_pci_slot: "0000:03:00.0", ctx: 4096 },
    ],
  })));
  await page.route("**/admin/library/disk", route => route.fulfill(json({
    models_dir: "/models", free_mb: 4096, total_mb: 8192, models,
  })));
  await page.route("**/admin/library/models/**", route => {
    if (deleteMode === "fail") {
      return route.fulfill(json({ error: { message: "Permission denied" } }, 500));
    }
    return route.fulfill(json({ freed_mb: 1024, failed: ["/models/qwen.gguf"] }, 200));
  });
  page.on("dialog", dialog => dialog.accept());

  await page.goto(origin);
  await page.locator("#library-disk-details summary").click();
  const disk = page.locator("#library-disk");
  await disk.getByRole("button", { name: "Delete" }).click();
  await disk.locator(".library-note.error").waitFor({ timeout: 2000 });
  const errText = await disk.locator(".library-note.error").textContent();
  if (!errText.includes("Permission denied")) throw new Error(`expected Permission denied message, got: ${errText}`);
  if (await disk.getByRole("button", { name: "Delete" }).isDisabled()) throw new Error("delete button stayed disabled after failure");

  deleteMode = "partial";
  await disk.getByRole("button", { name: "Delete" }).click();
  await page.waitForFunction(() => document.querySelector("#library-disk .library-note.error")?.textContent.includes("1 file(s) could not be deleted"), { timeout: 2000 });
}

export async function testDiscoverScopeAndRefresh({ page, origin }) {
  const requests = [];
  await page.route("**/admin/library/featured**", route => {
    const url = new URL(route.request().url());
    requests.push(url.pathname + url.search);
    const scope = url.searchParams.get("scope") || "verified";
    const entry = scope === "all"
      ? {
          id: "community/cool-model-GGUF",
          repo: "community/cool-model-GGUF",
          name: "Cool Model",
          author: "community",
          author_name: "community",
          converter: null,
          params: "",
          description: "4-bit GGUF (Q4_K_M) from Hugging Face",
          downloads: 1200,
          likes: 45,
          license: "mit",
          vision: false,
          pick: { file: "cool-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 4200, shards: 1, fit: "fits", need_mb: 5800 },
        }
      : {
          id: "google/gemma-4-12B-it-GGUF",
          repo: "google/gemma-4-12B-it-GGUF",
          name: "Gemma 4 12B",
          author: "google",
          author_name: "Google",
          converter: null,
          params: "12B",
          description: "4-bit GGUF (Q4_K_M) from Hugging Face",
          downloads: 50000,
          likes: 300,
          license: "gemma",
          vision: false,
          pick: { file: "gemma-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 7000, shards: 1, fit: "fits", need_mb: 9000 },
        };
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        vram_mb: 24576,
        gpu_name: "Arc Pro B60",
        offline: false,
        live: true,
        live_offline: false,
        scope,
        publishers: [{ id: "google", name: "Google", families: "Gemma" }],
        shelves: [{ id: "trending", title: "Trending for your GPU capacity", subtitle: "Popular Hugging Face GGUF models", entries: [entry.id] }],
        entries: [entry],
      }),
    });
  });

  await page.goto(`${origin}/#discover`);
  await page.waitForFunction(() => document.querySelector("#discover-featured")?.textContent.includes("Trending for your GPU capacity"));
  if (requests[0] !== "/admin/library/featured") throw new Error(`expected clean initial URL, got: ${requests[0]}`);
  if (!(await page.locator(".discover-card").innerText()).includes("300 likes")) throw new Error("likes count missing on dynamic card");

  await page.getByRole("button", { name: "All Hugging Face" }).click();
  await page.waitForFunction(() => document.querySelector(".discover-card")?.textContent.includes("Cool Model"));
  if (requests[1] !== "/admin/library/featured?scope=all") throw new Error(`expected scope=all URL, got: ${requests[1]}`);
  if (await page.locator(".discover-params").count() !== 0) throw new Error("empty params rendered parameters badge");

  await page.getByRole("button", { name: "Refresh" }).click();
  await page.waitForFunction(() => document.querySelector(".discover-refresh")?.textContent === "Refresh");
  if (requests.length !== 3) throw new Error(`expected 3 requests after refresh, got ${requests.length}: ${requests}`);
  if (requests[2] !== "/admin/library/featured?scope=all&refresh=true") throw new Error(`expected refresh URL, got: ${requests[2]}`);

  await page.setViewportSize({ width: 390, height: 844 });
  if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) throw new Error("Discover controls overflow on mobile");
}

export async function testDiscoverDraftOptionOnMainCard({ page, origin }) {
  const downloads = [];
  let repoCalls = 0;
  await page.route("**/admin/library/featured", route => route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      vram_mb: 24576,
      gpu_name: "Arc Pro B60",
      offline: false,
      live: true,
      live_offline: false,
      scope: "verified",
      publishers: [{ id: "LiquidAI", name: "Liquid AI", families: "LFM" }],
      shelves: [{ id: "trending", title: "Trending for your GPU capacity", subtitle: "Popular GGUFs", entries: ["LiquidAI/LFM3-1.7B-GGUF"] }],
      entries: [{
        id: "LiquidAI/LFM3-1.7B-GGUF",
        repo: "LiquidAI/LFM3-1.7B-GGUF",
        name: "LFM3 1.7B",
        author: "LiquidAI",
        author_name: "Liquid AI",
        converter: null,
        params: "1.7B",
        description: "4-bit GGUF (Q4_K_M) from Hugging Face",
        downloads: 5000,
        likes: 90,
        license: "other",
        vision: false,
        pick: { file: "LFM3-1.7B-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 1048, shards: 1, fit: "fits", need_mb: 2500 },
        draft: { file: "LFM3-1.7B-DFlash2-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 229, kind: "dflash", repo: "LiquidAI/LFM3-1.7B-DFlash2-GGUF" },
      }],
    }),
  }));
  await page.route("**/admin/library/repo**", route => {
    repoCalls++;
    return route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        repo: "LiquidAI/LFM3-1.7B-GGUF",
        vision: false,
        vram_mb: 24576,
        options: [{ file: "LFM3-1.7B-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 1048, shards: 1, fit: "fits", need_mb: 2500 }],
        drafts: [{ file: "MTP/dflash-LFM3-1.7B-Q4_K_M.gguf", quant: "Q4_K_M", size_mb: 229, kind: "dflash", repo: "LiquidAI/LFM3-1.7B-GGUF" }],
      }),
    });
  });
  await page.route("**/admin/library/download", route => {
    downloads.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ id: `j${downloads.length}`, status: "queued" }) });
  });

  await page.goto(`${origin}/#discover`);
  await page.waitForSelector(".discover-draft");
  const draftLabel = await page.locator(".discover-draft").innerText();
  if (!draftLabel.includes("Include draft model · 229 MB (DFlash)")) throw new Error(`unexpected draft label: ${draftLabel}`);
  const checkbox = page.locator(".discover-draft input[type=checkbox]");
  if (await checkbox.isChecked()) throw new Error("draft checkbox should be unchecked by default");
  await checkbox.check();
  await page.locator(".discover-card").getByRole("button", { name: /Download LFM3 1\.7B/ }).click();
  await page.waitForFunction(() => document.querySelectorAll(".discover-draft").length === 1);
  const start = Date.now();
  while (downloads.length < 2 && Date.now() - start < 2000) await page.waitForTimeout(25);
  if (downloads.length !== 2) throw new Error(`expected 2 downloads (main + draft), got ${downloads.length}`);
  if (downloads[0].repo !== "LiquidAI/LFM3-1.7B-GGUF" || downloads[0].file !== "LFM3-1.7B-Q4_K_M.gguf") throw new Error("wrong main download payload");
  if (downloads[1].repo !== "LiquidAI/LFM3-1.7B-DFlash2-GGUF" || downloads[1].file !== "LFM3-1.7B-DFlash2-Q4_K_M.gguf") throw new Error("wrong draft download payload");

  await page.locator(".discover-card").getByRole("button", { name: /Other versions/ }).click();
  await page.waitForSelector(".library-drafts");
  if (!(await page.locator(".library-drafts").innerText()).includes("Optional draft models")) throw new Error("draft section missing in Other versions");
  const toggleBtn = page.locator(".library-repo-actions").getByRole("button", { name: "Hide versions" });
  if ((await toggleBtn.getAttribute("aria-expanded")) !== "true") throw new Error("Hide versions button missing aria-expanded=true");
  await page.locator(".library-draft-row").getByRole("button", { name: "Download draft" }).click();
  await page.waitForFunction(() => document.querySelector(".library-draft-row button")?.textContent === "Queued");
  if (downloads.length !== 3 || downloads[2].file !== "MTP/dflash-LFM3-1.7B-Q4_K_M.gguf") throw new Error("draft button in Other versions sent wrong payload");

  await page.setViewportSize({ width: 390, height: 844 });
  if (await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) throw new Error("Discover draft option overflows mobile layout");

  // Collapse and re-expand the versions panel (without refetching), then close it and restore focus.
  await toggleBtn.click();
  if (await page.locator(".library-options").isVisible()) throw new Error("versions panel stayed visible after Hide versions");
  const expandBtn = page.locator(".library-repo-actions").getByRole("button", { name: "Compare versions" });
  if ((await expandBtn.getAttribute("aria-expanded")) !== "false") throw new Error("Compare versions button missing aria-expanded=false");
  const controlsId = await expandBtn.getAttribute("aria-controls");
  if (!controlsId || (await page.locator(".library-options").getAttribute("id")) !== controlsId) throw new Error("toggle missing matching aria-controls");
  await expandBtn.click();
  if (!(await page.locator(".library-options").isVisible())) throw new Error("versions panel did not reopen on Compare versions");
  if (repoCalls !== 1) throw new Error(`re-expanding refetched repo (${repoCalls} calls)`);
  await page.locator(".library-repo-actions").getByRole("button", { name: "Close other versions" }).click();
  if (await page.locator("#library-results .library-repo").count() !== 0) throw new Error("Close button did not dismiss other versions card");
  const focusedLabel = await page.evaluate(() => document.activeElement?.getAttribute("aria-label") || "");
  if (!focusedLabel.includes("Other versions of LFM3")) throw new Error(`focus not restored on close (got: ${focusedLabel})`);
}

export async function testInterruptedDownloadResumeAndDelete({ page, origin }) {
  const actions = [];
  const gb = 1024 ** 3;
  let jobs = [{
    id: "cut-1",
    repo: "org/BigModel-GGUF",
    file: "BigModel-Q4_K_M.gguf",
    status: "interrupted",
    bytes_done: 15 * gb,
    bytes_total: 20 * gb,
    started_at: 10,
  }];
  let failResume = true;
  await page.route("**/admin/library/jobs", route => route.fulfill({
    status: 200, contentType: "application/json", body: JSON.stringify({ jobs }),
  }));
  await page.route("**/admin/library/jobs/cut-1/resume", route => {
    if (failResume) {
      failResume = false;
      actions.push("resume-fail");
      return route.fulfill({ status: 400, contentType: "application/json", body: JSON.stringify({ detail: "Not enough disk space" }) });
    }
    actions.push("resume");
    jobs = [{ ...jobs[0], status: "queued" }];
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(jobs[0]) });
  });
  await page.route("**/admin/library/jobs/cut-1", route => {
    if (route.request().method() === "DELETE") {
      actions.push("delete");
      jobs = [];
      return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ deleted: "cut-1", freed_mb: 15360, freed_bytes: 15 * gb }) });
    }
    return route.fallback();
  });
  let diskLeftover = { leftover_mb: 0, leftover_bytes: 512 };
  await page.route("**/admin/library/disk", route => route.fulfill({
    status: 200, contentType: "application/json",
    body: JSON.stringify({ models_dir: "/models", free_mb: 51200, total_mb: 102400, models: [], ...diskLeftover, leftovers: [] }),
  }));

  await page.goto(origin);
  await page.waitForFunction(() => document.querySelector("#library-jobs")?.textContent.includes("Interrupted, 15 of 20 GB"));
  await page.locator("#library-disk-details summary").click();
  await page.waitForFunction(() => document.querySelector("#library-disk")?.textContent.includes("<1 MB in partial downloads"));
  diskLeftover = { leftover_mb: 15360, leftover_bytes: 15 * gb };
  await page.evaluate(() => libraryController.loadDisk());
  await page.waitForFunction(() => document.querySelector("#library-disk")?.textContent.includes("15.0 GB in partial downloads"));

  const deleteBtn = page.getByRole("button", { name: "Delete partial download BigModel-Q4_K_M.gguf" });
  const resumeBtn = page.getByRole("button", { name: "Resume download BigModel-Q4_K_M.gguf" });
  if (!(await deleteBtn.isVisible()) || !(await resumeBtn.isVisible())) {
    throw new Error("interrupted row missing Resume or Delete button");
  }
  await resumeBtn.click();
  await page.waitForFunction(() => document.querySelector("#library-recovery-status")?.textContent.includes("Could not resume download: Not enough disk space"));
  await page.getByRole("button", { name: "Resume download BigModel-Q4_K_M.gguf" }).click();
  await page.waitForFunction(() => document.querySelector("#library-jobs")?.textContent.includes("queued"));
  if (actions[0] !== "resume-fail" || actions[1] !== "resume") throw new Error(`expected resume-fail then resume, got ${actions}`);

  // Switch back to interrupted to exercise Delete as well.
  jobs = [{ id: "cut-1", repo: "org/BigModel-GGUF", file: "BigModel-Q4_K_M.gguf", status: "interrupted", bytes_done: 15 * gb, bytes_total: 20 * gb, started_at: 10 }];
  await page.evaluate(() => pollLibraryJobs({ refreshStatus: false }));
  await page.getByRole("button", { name: "Delete partial download BigModel-Q4_K_M.gguf" }).click();
  await page.waitForFunction(() => document.querySelector("#library-recovery-status")?.textContent.includes("Removed partial download files."));
  if (!actions.includes("delete")) throw new Error(`expected delete action, got ${actions}`);
}

