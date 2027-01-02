// Runs dashboard/bline.js against a small stand-in for the page and the server.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

globalThis.window = {};
new Function(readFileSync(new URL("../../src/arc_llama/static/dashboard/bline.js", import.meta.url), "utf8"))();

function page(server) {
  const parts = new Map();
  const element = id => {
    const on = {};
    return {
      id, textContent: "", hidden: ["bline", "bline-confirm", "bline-job"].includes(id), disabled: false, value: null,
      children: [],
      append(...items) { this.children.push(...items); },
      addEventListener: (kind, fn) => { on[kind] = fn; },
      setAttribute(name, value) { this[name] = value; },
      removeAttribute(name) { this[name] = null; },
      focus() {},
      click: () => on.click(),
    };
  };
  const el = id => {
    if (!parts.has(id)) parts.set(id, element(id));
    return parts.get(id);
  };
  // One box for each model: its name, what it needs, "already added", and the button.
  const box = n => {
    const [title, about, mark, button] = el("bline-models").children[n].children;
    return { title, about, mark, button };
  };
  const sent = [];
  const controller = window.ArcDashboard.createBLineController({
    document: { getElementById: el, createElement: element },
    authHeaders: (h = {}) => ({ ...h, Authorization: "Bearer t" }),
    fetchStatus: async () => { sent.push("refresh"); },
    sure: () => sure,
    wait: () => new Promise(resolve => setTimeout(resolve, 1)),
    request: async (path, init) => {
      if (init.method === "POST") sent.push([path, JSON.parse(init.body)]);
      const [status, body] = server(path.split("?")[0]);
      return { ok: status === 200, status, json: async () => body };
    },
  });
  controller.bind();
  return { el, box, sent, start: controller.start, sync: controller.sync };
}
let sure = true;
const until = async check => {
  for (let i = 0; i < 500; i += 1) {
    if (check()) return;
    await new Promise(resolve => setTimeout(resolve, 2));
  }
  assert.fail(`never happened: ${check}`);
};
const catalog = { models: [
  { id: "q", display_name: "Qwen4", needs: "A B60", notes: "Text only.", added: false },
  { id: "g", display_name: "Glimmer", needs: "A B60", notes: "Thinks.", added: false },
] };
const plan = { model: "q", image: "i@sha256:1", version: "v1", maker: "them", download_bytes: 46.1e9, free_bytes: 90e9, problem: "",
  license: "Apache-2.0", tried: "2026-12-28", folders: { model: "/models/q" } };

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
assert.deepEqual([0, 1].map(n => view.box(n).title.textContent), ["Qwen4", "Glimmer"]);
assert.equal(view.box(1).about.textContent, "Thinks. A B60.");
assert.equal(view.box(1).button["aria-label"], "Install Glimmer");
view.box(0).button.click();
assert.ok(view.box(1).button.disabled);
await until(() => !view.el("bline-confirm").hidden);
for (const words of ["46.1 GB for Qwen4", "90.0 GB free", "v1", "made by them, not by Arc Llama (Apache-2.0)",
  "tried this version on 2026-12-28, but didn't read all of its code", "in a Docker container as your user", "go to /models/q."]) {
  assert.ok(view.el("bline-question").textContent.includes(words), words);
}
view.el("bline-no").click();
assert.equal(view.el("bline-confirm").hidden, true);
assert.deepEqual(view.sent, []);
view.box(0).button.click();
await until(() => !view.el("bline-confirm").hidden);
jobs = [{ status: "running", model: "q", step: "Getting the model", done: 2e9, total: 45e9 }];
view.el("bline-yes").click();
await until(() => view.el("bline-status").textContent === "Qwen4. Getting the model: 2.0 GB of 45.0 GB");
assert.deepEqual(view.sent, [["/admin/bline/install", { model: "q", image: "i@sha256:1" }]]);
assert.equal(view.el("bline-progress").value, 2e9);
assert.ok(view.box(0).button.hidden && view.box(1).button.hidden);

// A reload in the middle picks the same job up, and Cancel reaches the server.
const reloaded = page(server);
void reloaded.start();
await until(() => !reloaded.el("bline-job").hidden);
reloaded.el("bline-cancel").click();
await until(() => reloaded.sent.length === 1);
assert.equal(reloaded.sent[0][0], "/admin/bline/cancel");
jobs = [{ status: "done", model: "q" }];
await until(() => view.sent.includes("refresh") && reloaded.sent.includes("refresh"));
// Only the one that was installed counts as added; the other can be installed next.
assert.ok(view.box(0).button.hidden && !view.box(0).mark.hidden);
assert.ok(!view.box(1).button.hidden && !view.box(1).button.disabled && view.box(1).mark.hidden);

// A newer version: one button for all models, which says what happens and offers nothing else afterwards.
const older = { update: "v2", models: catalog.models.map(model => ({ ...model, added: model.id === "q" })) };
jobs = [{ status: "idle" }];
view = page(path => (path === "/api/bline/catalog" ? [200, structuredClone(older)]
  : path === "/admin/bline/plan" ? [200, { ...plan, updates: true }] : server(path)));
await view.start();
assert.equal(view.el("bline-update").textContent, "Update B-Line to v2");
assert.equal(view.el("bline-update").hidden, false);
view.el("bline-update").click();
await until(() => !view.el("bline-confirm").hidden);
assert.ok(view.el("bline-question").textContent.startsWith("This updates B-Line, and stops a B-Line model that is loaded."));
assert.equal(view.el("bline-yes").textContent, "Update");
assert.ok(view.el("bline-update").hidden);
jobs = [{ status: "done", model: "q" }];
view.el("bline-yes").click();
await until(() => view.el("bline-status").textContent === "B-Line is up to date.");
assert.ok(view.el("bline-update").hidden);
// Nobody who has no B-Line model is asked to update it.
view = page(() => [200, { ...structuredClone(catalog), update: "v2" }]);
await view.start();
assert.ok(view.el("bline-update").hidden);

// Taking it off again: only without a model, only after a yes, and what stayed is named.
let kept = ["/x"];
view = page(path => (path === "/admin/bline/remove" ? [200, { kept }] : path === "/admin/bline/job" ? [200, { status: "idle" }]
  : [200, { ...structuredClone(catalog), removable_bytes: 1.1e9 }]));
await view.start();
assert.equal(view.el("bline-remove").textContent, "Remove B-Line (1.1 GB)");
view.sync([{ name: "q" }]);
assert.ok(view.el("bline-remove").hidden);
view.sync([]);
assert.equal(view.el("bline-remove").hidden, false);
sure = false;
view.el("bline-remove").click();
assert.deepEqual(view.sent, []);
sure = true;
view.el("bline-remove").click();
await until(() => view.el("bline-status").textContent === "Still there: /x.");
kept = [];
view.el("bline-remove").click();
await until(() => view.el("bline-status").textContent === "B-Line is removed.");
assert.ok(view.el("bline-remove").hidden);

// A refusal is said as it is, and trying again stays possible.
view = page(path => (path === "/admin/bline/plan" ? [200, { ...plan, problem: "Not enough disk space." }]
  : path === "/admin/bline/job" ? [200, { status: "error", error: "SHA-256 mismatch" }] : [200, structuredClone(catalog)]));
await view.start();
assert.equal(view.el("bline-status").textContent, "SHA-256 mismatch");
view.box(1).button.click();
await until(() => view.el("bline-status").textContent === "Not enough disk space.");
assert.equal(view.box(1).button.hidden, false);
assert.equal(view.el("bline-confirm").hidden, true);

// An install from before doesn't count as one now, and deleting the model brings the offer back.
view = page(path => (path === "/admin/bline/job" ? [200, { status: "done" }] : [200, structuredClone(catalog)]));
await view.start();
assert.equal(view.box(1).button.hidden, false);
view.sync([{ name: "g" }]);
assert.ok(view.box(1).button.hidden && !view.box(0).button.hidden);
view.sync([]);
assert.equal(view.box(1).button.hidden, false);

// Arc Llama restarted in the middle: no frozen progress bar.
jobs = [{ status: "running", step: "Getting the model", done: 1, total: 2 }, { status: "idle" }];
view = page(server);
await view.start();
assert.equal(view.el("bline-job").hidden, true);
assert.ok(view.el("bline-status").textContent.startsWith("The download stopped."));
assert.equal(view.box(0).button.hidden, false);

// Everything was there already, so the job is over before the first look.
jobs = [{ status: "idle" }];
view = page(server);
await view.start();
view.box(0).button.click();
await until(() => !view.el("bline-confirm").hidden);
jobs = [{ status: "done", model: "q" }];
view.el("bline-yes").click();
await until(() => view.el("bline-status").textContent === "Added Qwen4 to Your models.");

// Linux kernel 7.0 warning appears in the confirmation prompt without blocking install.
view = page(path => (path === "/admin/bline/plan"
  ? [200, { ...plan, kernel_warning: "Linux kernel 7.0 can drop the GPU (UR_RESULT_ERROR_DEVICE_LOST)." }]
  : server(path)));
await view.start();
view.box(0).button.click();
await until(() => !view.el("bline-confirm").hidden);
assert.ok(view.el("bline-question").textContent.startsWith("Warning: Linux kernel 7.0 can drop the GPU (UR_RESULT_ERROR_DEVICE_LOST). "));
assert.equal(view.el("bline-yes").disabled, false);
