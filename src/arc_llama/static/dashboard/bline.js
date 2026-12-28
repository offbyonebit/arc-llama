// Offers B-Line's model on PCs that can run it: ask first, then download with progress.
window.ArcDashboard = window.ArcDashboard || {};
window.ArcDashboard.createBLineController = function createBLineController({
  document: doc = document,
  request = (...args) => fetch(...args),
  authHeaders = (extra = {}) => extra,
  fetchStatus = async () => {},
  wait = ms => new Promise(resolve => setTimeout(resolve, ms)),
} = {}) {
  const el = id => doc.getElementById(id);
  const gb = bytes => `${(bytes / 1e9).toFixed(1)} GB`;
  let model = null;
  let plan = null;
  let watching = false;

  async function call(path, body) {
    const response = await request(path, {
      method: body ? "POST" : "GET",
      headers: authHeaders(body ? { "Content-Type": "application/json" } : {}),
      ...(body ? { body: JSON.stringify(body) } : {}),
    });
    const payload = await response.json().catch(() => ({}));
    if (response.ok) return payload;
    if (response.status === 401 || response.status === 403) throw new Error("Only the owner of this Arc Llama can do that.");
    throw new Error(typeof payload.detail === "string" ? payload.detail : "Arc Llama didn't answer. Try again.");
  }

  function show({ status = "", confirm = false, job = false }) {
    el("bline-status").textContent = status;
    el("bline-confirm").hidden = !confirm;
    el("bline-job").hidden = !job;
    el("bline-install").hidden = confirm || job || model.added;
  }

  async function ask() {
    el("bline-install").disabled = true;
    show({ status: "Checking this PC…" });
    try {
      plan = await call(`/admin/bline/plan?model=${encodeURIComponent(model.id)}`);
      if (plan.problem) {
        show({ status: plan.problem });
        return;
      }
      el("bline-question").textContent =
        `Download ${gb(plan.download_bytes)}? You have ${gb(plan.free_bytes)} free. `
        + `B-Line ${plan.version} and this model are made by ${plan.maker}, not by Arc Llama.`;
      show({ confirm: true });
      el("bline-yes").focus();
    } catch (error) {
      show({ status: error.message });
    } finally {
      el("bline-install").disabled = false;
    }
  }

  async function install() {
    show({ status: "Starting…", job: true });
    try {
      await call("/admin/bline/install", { model: plan.model, image: plan.image });
      await watch(true);
    } catch (error) {
      show({ status: error.message });
    }
  }

  // Follows the server's own job, so a reload or a second tab picks it up again.
  async function watch(seen = false) {
    if (watching) return;
    watching = true;
    try {
      let job = await call("/admin/bline/job");
      while (job.status === "running") {
        seen = true;
        const bar = el("bline-progress");
        if (job.total) {
          bar.max = job.total;
          bar.value = job.done;
        } else {
          bar.removeAttribute("value");
        }
        show({ status: job.total ? `${job.step}: ${gb(job.done)} of ${gb(job.total)}` : `${job.step}…`, job: true });
        await wait(1000);
        // One missed answer doesn't end the job.
        job = await call("/admin/bline/job").catch(() => job);
      }
      if (job.status === "done" && !seen) return; // an old one; the list of models knows better
      if (job.status === "done") {
        model.added = true;
        show({ status: "Added to Your models." });
        await fetchStatus(true);
      } else if (job.status === "cancelled") {
        show({ status: "Cancelled. Finished files are kept, so installing again goes on from here." });
      } else if (job.status === "error") {
        show({ status: job.error });
      } else if (seen) {
        show({ status: "The download stopped. Install again to go on from here." });
      }
    } finally {
      watching = false;
    }
  }

  // Added or deleted somewhere else on the page.
  function sync(models) {
    if (!model || watching || !el("bline-confirm").hidden) return;
    const added = models.some(entry => entry.name === model.id);
    if (added === model.added) return;
    model.added = added;
    show({ status: added ? "Already in Your models." : "" });
  }

  async function start() {
    try {
      const catalog = await call("/api/bline/catalog");
      model = catalog.models[0] || null;
      if (!model) return;
      el("bline-title").textContent = model.display_name;
      el("bline-about").textContent = `${model.notes} ${model.needs}.`;
      show({ status: model.added ? "Already in Your models." : "" });
      el("bline").hidden = false;
      await watch();
    } catch (_) {
      // Not offered here, or not signed in as the owner: the rest of the page doesn't need it.
    }
  }

  function bind() {
    el("bline-install").addEventListener("click", () => void ask());
    el("bline-yes").addEventListener("click", () => void install());
    el("bline-no").addEventListener("click", () => show({}));
    el("bline-cancel").addEventListener("click", () => {
      call("/admin/bline/cancel", {}).catch(error => { el("bline-status").textContent = error.message; });
    });
  }

  return { start, bind, sync };
};
