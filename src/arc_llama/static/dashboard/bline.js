// Offers B-Line's models on PCs that can run them: ask first, then download with progress.
window.ArcDashboard = window.ArcDashboard || {};
window.ArcDashboard.createBLineController = function createBLineController({
  document: doc = document,
  request = (...args) => fetch(...args),
  authHeaders = (extra = {}) => extra,
  fetchStatus = async () => {},
  sure = question => window.confirm(question),
  wait = ms => new Promise(resolve => setTimeout(resolve, ms)),
} = {}) {
  const el = id => doc.getElementById(id);
  const gb = bytes => `${(bytes / 1e9).toFixed(1)} GB`;
  let models = [];
  let plan = null;
  let update = "";
  let removable = 0;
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

  const nameOf = job => models.find(model => model.id === job.model)?.display_name ?? "B-Line";

  // The question, the progress and the status line are shared: only one install runs at a time.
  function show({ status = "", confirm = false, job = false }) {
    el("bline-status").textContent = status;
    el("bline-confirm").hidden = !confirm;
    el("bline-job").hidden = !job;
    el("bline-update").hidden = confirm || job || !update || !models.some(model => model.added);
    el("bline-remove").hidden = confirm || job || !removable || models.some(model => model.added);
    el("bline-remove").textContent = `Remove B-Line (${gb(removable)})`;
    el("bline-update").textContent = `Update B-Line to ${update}`;
    for (const model of models) {
      model.button.hidden = confirm || job || model.added;
      model.mark.hidden = !model.added;
    }
  }

  function add(model) {
    const make = (tag, text) => Object.assign(doc.createElement(tag), { textContent: text });
    const box = make("div", "");
    box.className = "bline-model";
    const about = make("p", `${model.notes} ${model.needs}.`);
    model.mark = make("p", "Already in Your models.");
    about.className = model.mark.className = "section-copy";
    model.button = make("button", "Install");
    model.button.type = "button";
    model.button.className = "secondary";
    model.button.setAttribute("aria-label", `Install ${model.display_name}`);
    model.button.addEventListener("click", () => void ask(model));
    box.append(make("h3", model.display_name), about, model.mark, model.button);
    el("bline-models").append(box);
  }

  async function ask(model) {
    const buttons = [el("bline-update"), el("bline-remove"), ...models.map(({ button }) => button)];
    for (const button of buttons) button.disabled = true; // one question at a time
    show({ status: "Checking this PC…" });
    try {
      plan = await call(`/admin/bline/plan?model=${encodeURIComponent(model.id)}`);
      if (plan.problem) {
        show({ status: plan.problem });
        return;
      }
      el("bline-question").textContent =
        (plan.kernel_warning ? `Warning: ${plan.kernel_warning} ` : "")
        + (plan.updates ? `This updates B-Line, and stops a B-Line model that is loaded. ` : "")
        + `Download ${gb(plan.download_bytes)} for ${model.display_name}? You have ${gb(plan.free_bytes)} free. `
        + `B-Line ${plan.version} and this version of the model are made by ${plan.maker}, not by Arc Llama (${plan.license}). `
        + `We tried this version on ${plan.tried}, but didn't read all of its code. It runs in a Docker container as your user `
        + `and can't open your other files, but it can use the graphics card and reach the network. The files go to ${plan.folders.model}.`;
      el("bline-yes").textContent = model.added ? "Update" : "Download and add it";
      show({ confirm: true });
      el("bline-yes").focus();
    } catch (error) {
      show({ status: error.message });
    } finally {
      for (const button of buttons) button.disabled = false;
    }
  }

  async function remove() {
    if (!sure("Remove B-Line from this computer? Its program, its cache and its downloaded model files go. Docker stays.")) return;
    show({ status: "Removing…" });
    el("bline-remove").disabled = true;
    try {
      const { kept } = await call("/admin/bline/remove", {});
      removable = kept.length ? removable : 0;
      show({ status: kept.length ? `Still there: ${kept.join("; ")}.` : "B-Line is removed." });
    } catch (error) {
      show({ status: error.message });
    } finally {
      el("bline-remove").disabled = false;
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
        const step = job.total ? `${job.step}: ${gb(job.done)} of ${gb(job.total)}` : `${job.step}…`;
        show({ status: `${nameOf(job)}. ${step}`, job: true });
        await wait(1000);
        // One missed answer doesn't end the job.
        job = await call("/admin/bline/job").catch(() => job);
      }
      if (job.status === "done" && !seen) return; // an old one; the list of models knows better
      if (job.status === "done") {
        const updated = models.some(model => model.added && model.id === job.model);
        for (const model of models) model.added ||= model.id === job.model;
        update = "";
        show({ status: updated ? "B-Line is up to date." : `Added ${nameOf(job)} to Your models.` });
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
  function sync(yours) {
    if (watching || !el("bline-confirm").hidden) return;
    let changed = false;
    for (const model of models) {
      const added = yours.some(entry => entry.name === model.id);
      changed ||= added !== model.added;
      model.added = added;
    }
    if (changed) show({});
  }

  async function start() {
    try {
      const catalog = await call("/api/bline/catalog");
      models = catalog.models;
      update = catalog.update || "";
      removable = catalog.removable_bytes || 0;
      if (!models.length) return;
      models.forEach(add);
      show({});
      el("bline").hidden = false;
      await watch();
    } catch (_) {
      // Not offered here, or not signed in as the owner: the rest of the page doesn't need it.
    }
  }

  function bind() {
    el("bline-yes").addEventListener("click", () => void install());
    el("bline-update").addEventListener("click", () => void ask(models.find(model => model.added)));
    el("bline-remove").addEventListener("click", () => void remove());
    el("bline-no").addEventListener("click", () => show({}));
    el("bline-cancel").addEventListener("click", () => {
      call("/admin/bline/cancel", {}).catch(error => { el("bline-status").textContent = error.message; });
    });
  }

  return { start, bind, sync };
};
