// Runs dashboard/bline.js against a small stand-in for the page and the server.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

globalThis.window = {};
new Function(readFileSync(new URL("../../src/arc_llama/static/dashboard/bline.js", import.meta.url), "utf8"))();

function page(server) {
  const parts = new Map();
  const el = id => {
    if (!parts.has(id)) {
      const on = {};
      parts.set(id, {
        id, textContent: "", hidden: ["bline", "bline-confirm", "bline-job"].includes(id), disabled: false, value: null,
        addEventListener: (kind, fn) => { on[kind] = fn; },
        removeAttribute(name) { this[name] = null; },
        focus() {},
        click: () => on.click(),
      });
    }
    return parts.get(id);
  };
  const sent = [];
  const controller = window.ArcDashboard.createBLineController({
    document: { getElementById: el },
    authHeaders: (h = {}) => ({ ...h, Authorization: "Bearer t" }),
    fetchStatus: async () => { sent.push("refresh"); },
    wait: () => new Promise(resolve => setTimeout(resolve, 1)),
    request: async (path, init) => {
      if (init.method === "POST") sent.push([path, JSON.parse(init.body)]);
      const [status, body] = server(path.split("?")[0]);
      return { ok: status === 200, status, json: async () => body };
    },
  });
  controller.bind();
  return { el, sent, start: controller.start, sync: controller.sync };
}
const until = async check => {
  for (let i = 0; i < 500; i += 1) {
    if (check()) return;
    await new Promise(resolve => setTimeout(resolve, 2));
  }
  assert.fail(`never happened: ${check}`);
};
const catalog = { models: [{ id: "q", display_name: "Qwen4", needs: "A B60", notes: "Text only.", added: false }] };
const plan = { model: "q", image: "i@sha256:1", version: "v1", maker: "them", download_bytes: 46.1e9, free_bytes: 90e9, problem: "" };

// Not offered here: the box stays hidden.
let view = page(() => [200, { models: [] }]);
await view.start();
assert.equal(view.el("bline").hidden, true);

// Asks, says no, asks again, says yes, shows progress, then refreshes the models.
let jobs = [{ status: "idle" }];
const nextJob = () => (jobs.length > 1 ? jobs.shift() : jobs[0]);
const server = path => (path === "/admin/bline/job" ? [200, nextJob()] : {
  "/api/bline/catalog": [200, structuredClone(catalog)], "/admin/bline/plan": [200, plan],
  "/admin/bline/install": [200, {}], "/admin/bline/cancel": [200, {}],
}[path]);
view = page(server);
await view.start();
assert.equal(view.el("bline").hidden, false);
view.el("bline-install").click();
await until(() => !view.el("bline-confirm").hidden);
for (const words of ["46.1 GB", "90.0 GB free", "v1", "made by them, not by Arc Llama"]) {
  assert.ok(view.el("bline-question").textContent.includes(words), words);
}
view.el("bline-no").click();
assert.equal(view.el("bline-confirm").hidden, true);
assert.deepEqual(view.sent, []);
view.el("bline-install").click();
await until(() => !view.el("bline-confirm").hidden);
jobs = [{ status: "running", step: "Getting the model", done: 2e9, total: 45e9 }];
view.el("bline-yes").click();
await until(() => view.el("bline-status").textContent === "Getting the model: 2.0 GB of 45.0 GB");
assert.deepEqual(view.sent, [["/admin/bline/install", { model: "q", image: "i@sha256:1" }]]);
assert.equal(view.el("bline-progress").value, 2e9);
assert.equal(view.el("bline-install").hidden, true);

// A reload in the middle picks the same job up, and Cancel reaches the server.
const reloaded = page(server);
void reloaded.start();
await until(() => !reloaded.el("bline-job").hidden);
reloaded.el("bline-cancel").click();
await until(() => reloaded.sent.length === 1);
assert.equal(reloaded.sent[0][0], "/admin/bline/cancel");
jobs = [{ status: "done" }];
await until(() => view.sent.includes("refresh") && reloaded.sent.includes("refresh"));
assert.equal(view.el("bline-install").hidden, true);

// A refusal is said as it is, and trying again stays possible.
view = page(path => (path === "/admin/bline/plan" ? [200, { ...plan, problem: "Not enough disk space." }]
  : path === "/admin/bline/job" ? [200, { status: "error", error: "SHA-256 mismatch" }] : [200, structuredClone(catalog)]));
await view.start();
assert.equal(view.el("bline-status").textContent, "SHA-256 mismatch");
view.el("bline-install").click();
await until(() => view.el("bline-status").textContent === "Not enough disk space.");
assert.equal(view.el("bline-install").hidden, false);
assert.equal(view.el("bline-confirm").hidden, true);

// An install from before doesn't count as one now, and deleting the model brings the offer back.
view = page(path => (path === "/admin/bline/job" ? [200, { status: "done" }] : [200, structuredClone(catalog)]));
await view.start();
assert.equal(view.el("bline-install").hidden, false);
view.sync([{ name: "q" }]);
assert.equal(view.el("bline-install").hidden, true);
view.sync([]);
assert.equal(view.el("bline-install").hidden, false);

// Arc Llama restarted in the middle: no frozen progress bar.
jobs = [{ status: "running", step: "Getting the model", done: 1, total: 2 }, { status: "idle" }];
view = page(server);
await view.start();
assert.equal(view.el("bline-job").hidden, true);
assert.ok(view.el("bline-status").textContent.startsWith("The download stopped."));
assert.equal(view.el("bline-install").hidden, false);

// Everything was there already, so the job is over before the first look.
jobs = [{ status: "idle" }];
view = page(server);
await view.start();
view.el("bline-install").click();
await until(() => !view.el("bline-confirm").hidden);
jobs = [{ status: "done" }];
view.el("bline-yes").click();
await until(() => view.el("bline-status").textContent === "Added to Your models.");
